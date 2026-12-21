from transformers import CLIPModel, CLIPProcessor

NAME = "openai/clip-vit-base-patch32"
CLIPModel.from_pretrained(NAME).save_pretrained("clip/model")
CLIPProcessor.from_pretrained(NAME).save_pretrained("clip/model")
print("saved clip/model")
