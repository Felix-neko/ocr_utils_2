#!/bin/bash
# Запускать копию из scratch после остановки клиента. Переносит только один заранее выбранный файл.
set -euo pipefail

refuse() { echo "$*" >&2; exit 1; }
require_stopped() {
    local state
    state="$(yandex-disk status 2>&1 || true)"
    [[ "$state" == 'Error: daemon not started' ]] || refuse "Остановка не подтверждена: $state"
    if pgrep -x yandex-disk >/dev/null; then
        refuse "Процесс yandex-disk ещё работает"
    else
        [[ $? == 1 ]] || refuse "Не удалось проверить процессы"
    fi
}

require_stopped
[[ $# == 3 ]] || refuse 'Ожидаются корень Я.Диска, имя ~digest-NNN и результат stat -c %d:%i:%s'
root=$1
name=$2
expected=$3
[[ "$root" == /* && "$root" != / && "$(realpath -e -- "$root")" == "$root" ]] || refuse "Проверьте корень"
[[ "$name" =~ ^~digest-[0-9]{3}$ ]] || refuse "Недопустимое имя файла"
src="$root/.sync/$name"
check_source() {
    [[ ! -L "$root/.sync" && ! -L "$src" && -f "$src" && -s "$src" ]] || refuse "Нет обычного файла $src"
    [[ "$(stat -c '%d:%i:%s' -- "$src")" == "$expected" ]] || refuse "Файл изменился после осмотра"
}
check_source
parent="$(dirname -- "$root")"
[[ "$(stat -c %d -- "$parent")" == "$(stat -c %d -- "$src")" ]] || refuse "Резервная папка на другом томе"
backup="$(mktemp -d -- "$parent/tmp_yadisk_${name:1}_backup_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
dest="$backup/$name"
echo "Резервная папка: $backup" >&2
require_stopped
check_source
mv -nT -- "$src" "$dest"
[[ ! -e "$src" && ! -L "$src" && ! -L "$dest" && -f "$dest" ]] || refuse "Проверьте обе папки"
[[ "$(stat -c '%d:%i:%s' -- "$dest")" == "$expected" ]] || refuse "Проверьте резервную копию"
printf '%s\n' "$dest"
