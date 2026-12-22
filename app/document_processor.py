
def extract_text(text):
    """
    Prepare extracted document text for processing.
    """
    cleaned_text = text.strip()
    return cleaned_text


if __name__ == "__main__":
    sample_text = "  Enterprise AI Assistant Project  "

    result = extract_text(sample_text)

    print("Original text:", repr(sample_text))
    print("Cleaned text:", repr(result))
