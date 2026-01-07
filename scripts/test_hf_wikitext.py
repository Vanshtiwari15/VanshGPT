from datasets import load_dataset

print("Starting...")
ds = load_dataset(
    "Salesforce/wikitext",
    "wikitext-103-raw-v1",
    download_mode="reuse_cache_if_exists"
)
print("Loaded dataset")
print(ds)