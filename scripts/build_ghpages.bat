@echo off
REM This script was copied from PythonQwt project
REM ======================================================
REM Build GitHub Pages documentation
REM ======================================================
REM Licensed under the terms of the MIT License
REM Copyright (c) 2020 Pierre Raybaut
REM (see PythonQwt LICENSE file for more details)
REM ======================================================

setlocal enabledelayedexpansion

@REM Get the target path for GitHub Pages from `DATALAB_GHPAGES` environment variable:
@REM if this variable is not defined, interrupt the script and show an error message
if not defined DATALAB_GHPAGES (
    echo ERROR: DATALAB_GHPAGES environment variable is not defined.
    echo Please define it to the path of the local clone of the GitHub Pages repository.
    echo For instance:
    echo     set DATALAB_GHPAGES=C:\Dev\DataLab-Platform.github.io
    echo.
    echo Then, run this script again.
    exit /b 1
)

call %~dp0utils GetScriptPath SCRIPTPATH
call %FUNC% GetLibName LIBNAME
call %FUNC% GetModName MODNAME
call %FUNC% SetPythonPath
call %FUNC% UsePython
call %FUNC% GetVersion DATALAB_VERSION
cd %SCRIPTPATH%\..

set QT_COLOR_MODE=light

@REM Build documentation ===============================================================
for %%L in (fr en) do (
    set LANG=%%L
    set TARGET=%DATALAB_GHPAGES%\%%L
    %PYTHON% doc/update_screenshots.py
    set "BUILD_ERROR=!errorlevel!"
    if not "!BUILD_ERROR!"=="0" (
        echo ERROR: Screenshot update failed for %%L ^(exit code !BUILD_ERROR!^). 1>&2
        goto :build_failed
    )
    if exist !TARGET! ( rmdir /s /q !TARGET! )
    sphinx-build -b html -D language=%%L doc !TARGET!
    set "BUILD_ERROR=!errorlevel!"
    if not "!BUILD_ERROR!"=="0" (
        echo ERROR: Sphinx build failed for %%L ^(exit code !BUILD_ERROR!^). 1>&2
        goto :build_failed
    )
)

call %FUNC% EndOfScript

exit /b 0

:build_failed
exit /b %BUILD_ERROR%
