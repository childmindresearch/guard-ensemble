from tyro.extras import SubcommandApp

from guard_ensemble.cli import catalog, pipeline, precompile, tensorize

app = SubcommandApp()
app.command(name="pipeline", is_default=True)(pipeline.command)
app.command(name="catalog")(catalog.command)
app.command(name="tensorize")(tensorize.command)
app.command(name="precompile")(precompile.command)


def main() -> None:
    app.cli()
