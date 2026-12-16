"""Parts of RAGPipeline, one concern per module.

Each module holds one mixin class; app/rag/pipeline.py combines them.
Methods reach each other through self/cls, so a method can live in any
mixin as long as its name is unique.
"""
