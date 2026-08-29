from pathlib import Path

import torch
from PIL import Image

from colpali_engine.models import ColPali, ColPaliProcessor
from colpali_engine.utils.torch_utils import get_torch_device

PAGES_DIR = Path(__file__).parent / "pages"
QUERIES = [
    "What was the company's revenue in 2025?",
    "What year is this annual report for?",
    "How many apps have been launched?",
]
TOP_K = 5

image_paths = sorted(
    path for path in PAGES_DIR.iterdir()
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
)

if not image_paths:
    raise FileNotFoundError(f"No page images found in: {PAGES_DIR}")

device = get_torch_device("auto")
model_name = "vidore/colpali"

model = ColPali.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map=device,
).eval()
processor = ColPaliProcessor.from_pretrained(model_name)

# 3080 Ti 12GB: encode one page at a time to avoid GPU out-of-memory errors.
document_embeddings = []
with torch.no_grad():
    for index, image_path in enumerate(image_paths, start=1):
        image = Image.open(image_path).convert("RGB")
        batch = processor.process_images([image]).to(model.device)
        embedding = model(**batch)
        document_embeddings.append(embedding[0].cpu())
        print(f"Encoded {index}/{len(image_paths)}: {image_path.name}")

document_embeddings = torch.stack(document_embeddings).to(model.device)

with torch.no_grad():
    query_batch = processor.process_queries(QUERIES).to(model.device)
    query_embeddings = model(**query_batch)

scores = processor.score_multi_vector(query_embeddings, document_embeddings)

for query, query_scores in zip(QUERIES, scores):
    print(f"\nQuery: {query}")
    top_scores, top_indices = torch.topk(query_scores, k=min(TOP_K, len(image_paths)))
    for rank, (score, index) in enumerate(zip(top_scores, top_indices), start=1):
        print(f"{rank}. {image_paths[index].name}\t{score.item():.4f}")