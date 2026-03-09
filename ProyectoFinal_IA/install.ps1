# Script de instalación automática
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "INSTALANDO DEPENDENCIAS DEL PROYECTO" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Verificar Python
try {
    python --version
    Write-Host "✅ Python detectado" -ForegroundColor Green
} catch {
    Write-Host "❌ Python no encontrado. Instalando..." -ForegroundColor Red
    # Instalar Python automáticamente (opcional)
    # winget install Python.Python.3.11
    exit 1
}

# Actualizar pip
Write-Host "
🔄 Actualizando pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Instalar dependencias
Write-Host "
📦 Instalando paquetes..." -ForegroundColor Yellow
pip install numpy pandas scikit-learn matplotlib seaborn jupyter notebook tqdm

# Instalar TensorFlow (puede tomar tiempo)
Write-Host "
🧠 Instalando TensorFlow..." -ForegroundColor Yellow
pip install tensorflow

Write-Host "
✅ Instalación completada!" -ForegroundColor Green
Write-Host "
Para ejecutar: python src\main.py" -ForegroundColor White
