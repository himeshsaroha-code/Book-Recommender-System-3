from huggingface_hub import HfApi

api = HfApi()

# Upload the large folder to the space (repo already exists)
api.upload_large_folder(
    folder_path=".",
    repo_id="Himesh2008/book-recommender-system",
    repo_type="space",
    private=False
)

print("Folder uploaded successfully.")
