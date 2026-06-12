# Desplegar el panel del Mundial 2026

El panel es una app Flask que se sirve en producción con **gunicorn**. Estos archivos ya
están listos: `requirements.txt` (liviano), `render.yaml`, `Procfile`, login por contraseña
y persistencia en disco vía la variable `DATA_DIR`.

> Yo dejé todo el código listo. La cuenta y el clic de "deploy" los haces tú (no puedo crear
> cuentas ni introducir tus credenciales).

---

## Paso 0 — Subir el proyecto a GitHub (común a ambas opciones)

```bash
cd /Users/kevinmoran/Documents/PERSONAL/analisis-mundial-2026
git init
git add .
git commit -m "Panel predictivo Mundial 2026"
# crea un repo vacío en github.com y luego:
git remote add origin https://github.com/TU_USUARIO/analisis-mundial-2026.git
git branch -M main
git push -u origin main
```

El `.gitignore` ya excluye el entorno virtual, cachés y tus resultados locales.

---

## Opción A — Render (recomendado)

1. Entra a https://render.com y crea cuenta (puedes usar tu GitHub).
2. **New > Blueprint**, elige tu repo. Render lee `render.yaml` solo y configura todo.
3. En la pantalla de variables, define **`APP_PASSWORD`** con la contraseña que quieras
   para el panel (es el único secreto que debes poner a mano).
4. **Apply** y espera el build (3-6 min la primera vez).
5. Te da una URL tipo `https://mundial-2026.onrender.com`. Para entrar: usuario cualquiera,
   contraseña = la que pusiste.

Notas:
- El `render.yaml` usa el plan **starter** (~7 USD/mes) porque incluye **disco persistente**
  (en `/var/data`) para que tus resultados ingresados sobrevivan a reinicios y redeploys.
- **¿Quieres probar gratis?** Cambia `plan: starter` por `plan: free` y **borra el bloque
  `disk:`** del `render.yaml`. Funciona, pero: (a) la instancia se duerme tras inactividad
  y el primer acceso tarda ~1 min (reentrena), y (b) **los resultados que ingreses se
  borran** en cada reinicio (disco efímero). Útil para demo, no para todo el Mundial.

---

## Opción B — Railway

1. Entra a https://railway.app y crea cuenta con GitHub.
2. **New Project > Deploy from GitHub repo**, elige tu repo. Railway detecta el `Procfile`.
3. En **Variables** agrega:
   - `APP_PASSWORD` = tu contraseña.
   - `DATA_DIR` = `/data`
4. En **Settings > Volumes**, crea un volumen montado en **`/data`** (persistencia de
   resultados).
5. Deploy. Railway te da una URL pública (en **Settings > Networking > Generate Domain**).

---

## Consideraciones (importante)

- **Memoria**: la app carga pandas + entrena XGBoost/Poisson. Necesita ~512 MB. Si ves
  errores de "out of memory" al recalcular, sube al plan con 2 GB.
- **Tiempo de cálculo**: entrenar y "Recalcular" tarda ~20-60 s según la CPU del plan. Es
  normal; el botón muestra el spinner mientras tanto.
- **Tus resultados ya ingresados**: viven en tu `data/manual_results.csv` local y NO se
  suben a git (por privacidad). La instancia desplegada arranca con los resultados que ya
  tenga el dataset base; los que registres en la nube se guardan en el disco persistente.
  Si quieres llevar los que ya cargaste, vuelve a ingresarlos en el panel desplegado.
- **Seguridad**: con `APP_PASSWORD` el panel pide login. Sin esa variable, queda abierto a
  cualquiera con la URL.

## Local (sin cambios)

Para correrlo en tu máquina sigue igual:
```bash
.venv/bin/python web/app.py        # http://127.0.0.1:5055
```
Para reinstalar todo en una máquina nueva (incluye herramientas de desarrollo):
```bash
pip install -r requirements-dev.txt
```
