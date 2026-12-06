                  USER
                    |
                    v
               React Frontend
                    |
                    |
                    v
                 FastAPI <done>
                    |
                    v
             LangGraph Agent
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
       RAG         MCP        Memory
        |           |           |
        v           v           v
      Faiss     External    PostgreSQL
                 Services
                    |
                    v
                LLM API


          SUPPORTING SERVICES
          -------------------
          Redis       -> Caching / Queue
          LangSmith   -> Observability
          RAGAS       -> Evaluation


             DEPLOYMENT
             ----------
          Docker / Compose
                 |
                 v
              AWS ECS
                 |
                 v
             AWS Cloud
                 |
                 v
           GitHub Actions
                 |
                 v
                CI/CD
            