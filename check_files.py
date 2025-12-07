from huggingface_hub import HfApi

api = HfApi()

# List files in the space
files = api.list_repo_files(repo_id="Himesh2008/book-recommender-system", repo_type="space")

print("Files in the space:")
for file in files:
    print(file)
