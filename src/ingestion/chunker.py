from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:

    def __init__(
        self,
        chunk_size=500,
        chunk_overlap=100
    ):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def chunk_documents(self, documents):

        chunks = []

        for doc in documents:

            split_texts = self.splitter.split_text(doc["content"])

            for idx, text in enumerate(split_texts):

                chunks.append({
                    "chunk_id": f"{doc['source']}_{idx}",
                    "content": text,
                    "source": doc["source"],
                    "file_name": doc["file_name"],
                    "file_type": doc["file_type"]
                })

        return chunks