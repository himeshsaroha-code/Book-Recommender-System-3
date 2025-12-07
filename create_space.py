from huggingface_hub import HfApi

api = HfApi()

# Create the space with gradio SDK
api.create_repo(
    repo_id="Himesh2008/book-recommender-system",
    repo_type="space",
    space_sdk="gradio",
    private=False,
    exist_ok=True
)

print("Space created successfully.")
