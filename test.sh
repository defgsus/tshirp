coverage run --branch --source=tshirp/ -m unittest discover tests/ "$@" || exit 1
coverage report -m

