from fastapi import FastAPI
import uvicorn
from CNN.api import mnist, fashion, cifar10


check_image_app = FastAPI()

house_app = FastAPI()
house_app.include_router(mnist.mnist_router)
house_app.include_router(fashion.fashion_router)
house_app.include_router(cifar10.cifar_router)


if __name__ == "__main__":
    uvicorn.run(house_app, host="127.0.0.1", port=7001)

