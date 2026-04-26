#fichero que renombra las imagenes del dataset 1, para que tengan el mismo formato que el dataset 2
import os

for i, filename in enumerate(os.listdir(".")):
    if filename.endswith(".jpg"):
        new_filename = f"ds1_frame_{i + 1}.jpg"
        os.rename(filename, new_filename)
        