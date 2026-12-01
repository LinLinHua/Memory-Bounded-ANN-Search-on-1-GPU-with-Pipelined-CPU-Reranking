# Initialize CARC modules even when sbatch was submitted by a non-login SSH shell.
if ! type module >/dev/null 2>&1; then
    _hs_init_modules() {
        local restore_u=0 rc
        case $- in *u*) restore_u=1; set +u ;; esac
        if [ -r /etc/profile.d/modules.sh ]; then
            source /etc/profile.d/modules.sh
            rc=$?
        else
            echo "CARC module initialization not found" >&2
            rc=1
        fi
        if [ "$restore_u" -eq 1 ]; then set -u; fi
        return "$rc"
    }
    _hs_init_modules || return 1
    unset -f _hs_init_modules
fi
type module >/dev/null 2>&1 || return 1
