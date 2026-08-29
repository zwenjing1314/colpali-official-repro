import torch
from PIL import Image

from colpali_engine.models import ColPali, ColPaliProcessor
from colpali_engine.utils.torch_utils import get_torch_device

model_name = "vidore/colpali"
device = get_torch_device("auto")

model = ColPali.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map=device,
).eval()

processor = ColPaliProcessor.from_pretrained(model_name)

images = [
    Image.new("RGB", (448, 448), color="white"),
    Image.new("RGB", (448, 448), color="lightgray"),
]
queries = [
    "What information is shown on this page?",
    "Which page is relevant to a financial report?",
]

batch_images = processor.process_images(images).to(model.device)
batch_queries = processor.process_queries(queries).to(model.device)

with torch.no_grad():
    image_embeddings = model(**batch_images)
    query_embeddings = model(**batch_queries)

scores = processor.score_multi_vector(query_embeddings, image_embeddings)

print("device:", device)
print("query embedding shape:", query_embeddings.shape)
print("image embedding shape:", image_embeddings.shape)
print("score shape:", scores.shape)
print(scores)