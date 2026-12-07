# Данные

В [stand_api/](stand_api/) лежат готовые журналы стенда: `train` для обучения, `val` для выбора порогов, `test` для оценки качества и `normal_test` для измерения времени на обычных запросах.

Для архивных выборок поместите исходные файлы в `data_raw/` в корне проекта:

- [Zanbil](https://doi.org/10.7910/DVN/3QBYB5) – архив `zanbil/ext-zanbil.zip` с файлом `access.log`.
- [AIT-LDS V2.0](https://zenodo.org/records/5789064) (CC BY-NC-SA 4.0) – в `ait_santos/` нужны файлы `gather__webserver__logs__apache2__<узел>-access.log` из `santos.zip` для узлов `mail.smith.santos.com` и `cloud.smith.santos.com`, включая версии `.1`, `.2` и `.3`.
- [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) – журнал Zeek за 21.02.2018 в формате JSON Lines: `cic2018_wed/logs_part2/http.log`.

Подготовка архивных выборок: `python -m src.preparation.prepare_data` из корня проекта.
