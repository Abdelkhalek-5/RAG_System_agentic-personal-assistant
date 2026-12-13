import { QdrantVectorStore } from "@langchain/qdrant";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";

const BATCH_SIZE = 96;
let store;

// Created on first use, so environment variables are already loaded.
export function getVectorStore() {
  if (!store) {
    const embeddings = new GoogleGenerativeAIEmbeddings({
      apiKey: process.env.GEMINI_API_KEY,
      model: "gemini-embedding-2",
    });

    // The collection is created automatically (cosine distance) if missing.
    store = new QdrantVectorStore(embeddings, {
      url: process.env.QDRANT_URL,
      apiKey: process.env.QDRANT_API_KEY || undefined,
      collectionName: process.env.QDRANT_COLLECTION,
    });
  }
  return store;
}

export async function addChunks(chunks) {
  const vectorStore = getVectorStore();
  for (let i = 0; i < chunks.length; i += BATCH_SIZE) {
    await vectorStore.addDocuments(chunks.slice(i, i + BATCH_SIZE));
  }
}