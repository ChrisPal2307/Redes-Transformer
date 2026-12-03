<h1>Red Neuronal: The transformer</h1>
<p>
Traductor Inglés-Español basado en la arquitectura de un transformador. Este modelo cuenta con aproximadamente 27 millones de parámetros entrenados en 6 horas.
</p>
<br><br>
<p align="center">
  <img src="images/translator.gif" width="400">
</p>
<p align="center">
   Model testing with local API
</p>
<br><br>
<p align="center">
  <img src="images/transformer.png" alt="Arquitectura-transformador" width="400">
</p>
<p align="center">
   The Transformer - model architecture
</p>

## Servidor local

Para iniciar la API y recibir solicitudes de traducción en `/translate`:

```bash
python -m uvicorn server:app --app-dir NN --host 127.0.0.1 --port 8000 --reload
```


<h2>Referencias</h2>
<a href="https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf" target="_blank"> 
Attention is All you Need (2017)
</a>
<br>
<a href="https://github.com/JACantoral/DL_fundamentals" target="_blank">
DL Fundamentals
</a>
