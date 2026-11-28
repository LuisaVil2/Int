# Banco de pruebas de traducción de texto

Compara OPUS‑MT en CPU con el adaptador DeepSeek de Int. Usa exclusivamente el corpus ficticio versionado de Fase 3. Ambos reciben el texto exacto del turno y su idioma fuente explícito, sin historial ni glosario. DeepSeek conserva su instrucción y sus reintentos actuales. OPUS‑MT traduce directamente cada turno con el modelo de la dirección indicada. Los cortes de captura se excluyen y quedan identificados en el JSON. El banco funciona aparte del motor en vivo y no invoca micrófono, detección del idioma fuente, STT, TTS ni reproducción.

## Preparación local

Comandos desde la raíz del repositorio en PowerShell con Python 3.11 o 3.12. Las dependencias de OPUS‑MT son solo para este experimento.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install transformers==4.57.6 sentencepiece==0.2.1
```

Descarga los pesos públicos una vez. Estos comandos solo descargan archivos, sin enviar diálogos.

```powershell
$weights = 'config.json,generation_config.json,tokenizer_config.json,source.spm,target.spm,vocab.json,pytorch_model.bin'
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Helsinki-NLP/opus-mt-en-es', revision='5bc4493d463cf000c1f0b50f8d56886a392ed4ab', local_dir='../opus-models/en-es', allow_patterns='$weights'.split(','))"
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Helsinki-NLP/opus-mt-es-en', revision='c96e2c5399ebfae4fc43d9669556b9afa74bb69d', local_dir='../opus-models/es-en', allow_patterns='$weights'.split(','))"
```

Ejecuta OPUS‑MT localmente. El adaptador verifica que los pesos correspondan a las dos revisiones fijadas, carga los archivos desde disco y hace la inferencia sin conexión.

```powershell
.\.venv\Scripts\python.exe -m src.simulation.text_bench --engine opus-mt --models ../opus-models --threads 2 --output ../text-local.json
.\.venv\Scripts\python.exe -m pytest -q tests/test_text_bench.py
```

Para una corrida pareada, configura `DEEPSEEK_API_KEY` mediante el gestor de secretos de tu sesión. Usa `DEEPSEEK_MODEL` y `DEEPSEEK_BASE_URL` si tu proveedor requiere una configuración distinta a la de Int. El banco solo invoca ese servicio con `--allow-external`, que autoriza enviar el texto ficticio que acompaña al repositorio. Mantén la clave y las salidas fuera del repositorio. Usa un nombre nuevo para cada informe.

```powershell
.\.venv\Scripts\python.exe -m src.simulation.text_bench --engine both --models ../opus-models --threads 2 --allow-external --output ../text-comparison.json
```

## Lectura de resultados

- El informe conserva la huella del corpus, las claves de cada turno y los resultados por escenario y dirección. Una corrida bloqueada se reporta como tal y el comando devuelve un código distinto de cero.
- `attempts` conserva los candidatos estructurados disponibles antes del filtro de DeepSeek. Las respuestas que no se pudieron interpretar como objetos válidos se representan con `null`. La salida posterior al filtro se registra aparte. El texto íntegro del proveedor antes de interpretar su estructura no se guarda.
- Una alerta marca un invariante o una condición de revisión. La categoría `candidate` indica que el adaptador devolvió texto utilizable para evaluación. Estos datos no determinan si una traducción conserva el significado. Compara los mismos turnos en una revisión bilingüe, con los nombres de los motores ocultos, y confirma cambios de sentido, omisiones, adiciones y gravedad antes de elegir un motor.
- La medición usa tiempo de pared por llamada al adaptador, incluidos reintentos y red de DeepSeek cuando correspondan. La carga de modelos locales, incluida la verificación de los pesos, se mide aparte. Los percentiles incluyen llamadas fallidas cuando hay un tiempo registrado. El costo facturado, el uso de memoria, la calidad confirmada y la latencia con audio quedan pendientes.

Modelos usados en la preparación. [OPUS‑MT EN→ES](https://huggingface.co/Helsinki-NLP/opus-mt-en-es/tree/5bc4493d463cf000c1f0b50f8d56886a392ed4ab) · [OPUS‑MT ES→EN](https://huggingface.co/Helsinki-NLP/opus-mt-es-en/tree/c96e2c5399ebfae4fc43d9669556b9afa74bb69d).
