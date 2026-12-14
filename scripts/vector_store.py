"""
FAISS Vector Store for SafeVision
"""
import numpy as np
import json
from pathlib import Path
import faiss
from config import FAISS_INDEX_PATH, FAISS_EMBEDDING_DIM


class FAISSVectorStore:
    def __init__(self, index_path=FAISS_INDEX_PATH, embedding_dim=FAISS_EMBEDDING_DIM):
        """Initialize FAISS vector store"""
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        
        # Try to load existing index
        self.index_file = self.index_path / "faiss.index"
        self.metadata_file = self.index_path / "metadata.json"
        
        if self.index_file.exists():
            self.index = faiss.read_index(str(self.index_file))
            with open(self.metadata_file, 'r') as f:
                self.metadata = json.load(f)
            print(f"✓ Loaded existing FAISS index with {self.index.ntotal} vectors")
        else:
            # Create new index
            self.index = faiss.IndexFlatL2(embedding_dim)
            self.metadata = []
            print(f"✓ Created new FAISS index (dim={embedding_dim})")
    
    def add_embedding(self, embedding, detection_info):
        """
        Add an embedding to the index
        embedding: numpy array of shape (embedding_dim,)
        detection_info: dict with detection information
        """
        if not isinstance(embedding, np.ndarray):
            embedding = np.array(embedding, dtype=np.float32)
        
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        
        embedding = embedding.astype(np.float32)
        
        # Add to index
        self.index.add(embedding)
        
        # Store metadata
        meta = {
            "id": len(self.metadata),
            "detection_info": detection_info
        }
        self.metadata.append(meta)
    
    def search_similar(self, embedding, k=5):
        """
        Search for similar embeddings
        Returns: list of (distance, metadata) tuples
        """
        if not isinstance(embedding, np.ndarray):
            embedding = np.array(embedding, dtype=np.float32)
        
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        
        embedding = embedding.astype(np.float32)
        
        distances, indices = self.index.search(embedding, min(k, self.index.ntotal))
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append({
                    "distance": float(distances[0][i]),
                    "metadata": self.metadata[int(idx)]
                })
        
        return results
    
    def save(self):
        """Save index and metadata to disk"""
        faiss.write_index(self.index, str(self.index_file))
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"✓ Saved FAISS index with {self.index.ntotal} vectors")
    
    def clear(self):
        """Clear all data"""
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata = []
        print("✓ Cleared FAISS index")
    
    def get_stats(self):
        """Get index statistics"""
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "metadata_count": len(self.metadata)
        }


class SimpleEmbedder:
    """Simple embedder using random vectors (replace with actual embedding model)"""
    
    def __init__(self, dim=FAISS_EMBEDDING_DIM):
        self.dim = dim
    
    def embed_text(self, text):
        """Generate embedding for text (placeholder)"""
        # In production, use sentence-transformers or similar
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(self.dim).astype(np.float32)
    
    def embed_detection(self, detection_dict):
        """Generate embedding from detection info"""
        text = f"{detection_dict.get('class', '')} {detection_dict.get('confidence', 0)}"
        return self.embed_text(text)


if __name__ == "__main__":
    store = FAISSVectorStore()
    embedder = SimpleEmbedder()
    
    # Test
    test_detection = {"class": "person", "confidence": 0.95}
    embedding = embedder.embed_detection(test_detection)
    store.add_embedding(embedding, test_detection)
    store.save()
    
    print(f"✓ Vector store stats: {store.get_stats()}")
