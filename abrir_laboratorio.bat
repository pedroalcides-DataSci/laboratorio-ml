@echo off
chcp 65001 >nul
rem Abre o laboratório com dois cliques. Só precisa do uv instalado (veja o README.md).
title Laboratório de Machine Learning
cd /d "%~dp0"

rem Dois cliques dentro do ZIP: o Windows abre só este arquivo, sem o resto do projeto.
if not exist "pyproject.toml" goto falta_extrair
where uv >nul 2>nul || goto falta_uv

echo Abrindo o laboratório no navegador...
echo Na primeira vez demora alguns minutos, porque baixa o Python e as bibliotecas.
echo Deixe esta janela aberta enquanto usa o laboratório. Para encerrar, feche a janela.
echo.
call uv run laboratorio-ml
if %errorlevel% neq 0 goto falhou
exit /b 0

:falta_extrair
echo Não achei o resto do projeto ao lado deste arquivo.
echo Se você abriu direto do ZIP: clique nele com o botão direito, escolha "Extrair tudo"
echo e abra este arquivo na pasta extraída.
goto esperar

:falta_uv
echo Não achei o uv, o programa que baixa o Python e as bibliotecas.
echo Para instalar, abra o PowerShell e cole:
echo.
echo     winget install --id=astral-sh.uv -e
echo.
echo Se você acabou de instalar, reinicie o computador e tente de novo.
goto esperar

:falhou
echo.
echo O laboratório parou com um erro (veja as linhas acima).
echo O README.md tem a seção "Se algo der errado".

:esperar
echo.
pause
exit /b 1
