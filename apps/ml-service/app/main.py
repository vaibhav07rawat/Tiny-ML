from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import dataset, training, features, tinyml, prediction

app = FastAPI(
    title="TinyML AutoML Platform ML Service",
    description="Python FastAPI Microservice handles data profiles, training classifiers, and TFLite compilation.",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route namespaces
app.include_router(dataset.router)
app.include_router(training.router)
app.include_router(features.router)
app.include_router(tinyml.router)
app.include_router(prediction.router)

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "ml-service"}
