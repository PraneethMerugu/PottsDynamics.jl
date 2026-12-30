#!/bin/bash
# Self-test of model-preflight.sh: planted violations must fail with the right message, and
# clean trees must pass. Uses throwaway repositories under a temporary directory and a stub
# in place of Runic, so no Julia runs.
#
#   tools/agents/test-preflight.sh
set -uo pipefail
preflight=$(cd "$(dirname "$0")" && pwd)/model-preflight.sh
tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.org GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.org
printf '#!/bin/bash\nexit 0\n' > "$tmp/runic-ok"
printf '#!/bin/bash\necho "stub: not formatted"\nexit 1\n' > "$tmp/runic-bad"
chmod +x "$tmp/runic-ok" "$tmp/runic-bad"
export POTTS_PREFLIGHT_JULIA=$tmp/runic-ok

passed=0 failed=0
data=lib/PottsModels/reproductions/data
rec=$data/90/record-1
sum() { sha256sum < "$1" | cut -d' ' -f1; }
commit() { git add -A && git commit -qm "${1:-change}"; }

# a repository on branch `work`, one commit ahead of its `main`
fresh() {
    rm -rf "$tmp/repo" && mkdir "$tmp/repo" && cd "$tmp/repo" && git init -qb main || exit 1
    mkdir -p src docs/design docs/agent-memory lib/PottsModels/src "$rec" "$data/90/scripts" "$data/80/old"
    seq 30 | sed 's/^/engine line /' > src/engine.jl
    printf '# Decisions\n\n## D-001 First\n\n- One.\n' > docs/design/DECISIONS.md
    echo '# Memory' > docs/agent-memory/MEMORY.md
    echo 'model() = 1' > lib/PottsModels/src/model.jl
    printf 'run\tvalue\n1\t2\n' > "$rec/runs.tsv"
    echo 'run()' > "$data/90/scripts/run.jl"
    {
        echo 'commit = "abc"'
        echo "frozen_d190_sha256 = \"$(printf 'a%.0s' $(seq 64))\""
        echo '[sha256]'
        echo "\"runs.tsv\" = \"$(sum "$rec/runs.tsv")\"   # a comment"
        echo "\"scripts/run.jl\" = \"$(sum "$data/90/scripts/run.jl")\""
        echo "\"src/model.jl\" = \"$(sum lib/PottsModels/src/model.jl)\""
        echo
        echo '[stage.a]'
        echo 'runs = 3'
    } > "$rec/provenance.toml"
    printf 'commit = "abc"\nfrozen_d190_sha256 = "%s"\n' "$(printf 'b%.0s' $(seq 64))" > "$data/80/old/provenance.toml"
    echo x > "$data/80/old/runs.tsv"
    commit base
    git switch -qc work
    echo 'other() = 2' > lib/PottsModels/src/other.jl
    commit "add a model"
}

# expect <name> <exit> <text that the output has, or ''> [preflight options]
expect() {
    local name=$1 code=$2 text=$3 out rc
    shift 3
    out=$(timeout -s KILL 10 "$preflight" "$@" "$tmp/repo" main 2>&1) # a hang is a failed case
    rc=$?
    if [ $rc = "$code" ] && { [ -z "$text" ] || grep -qF -- "$text" <<< "$out"; } &&
        { [ -z "${secret:-}" ] || ! grep -qF -- "$secret" <<< "$out"; }; then
        echo "ok    $name"
        passed=$((passed + 1))
    else
        echo "WRONG $name (exit $rc, expected $code and '$text')"
        sed 's/^/      /' <<< "$out"
        failed=$((failed + 1))
    fi
    secret=
}

# --- usage
out=$("$preflight" 2>&1); rc=$?
if [ $rc = 2 ] && grep -q '^usage:' <<< "$out" && ! grep -q unbound <<< "$out"; then
    echo "ok    no argument: usage"; passed=$((passed + 1))
else
    echo "WRONG no argument (exit $rc): $out"; failed=$((failed + 1))
fi

# --- clean trees
fresh; expect "clean model branch" 0 "preflight OK"
fresh; expect "clean model branch, coordinator" 0 "preflight OK" --coordinator
fresh; echo x > untracked; expect "worktree not clean" 1 "worktree not clean"
fresh; echo 'trailing ' > notes.md; commit; expect "trailing whitespace" 1 "git diff --check"

fresh; printf 'a\tb\n1\t\n' > t.tsv; commit; expect "allowed: empty last column of a TSV" 0 "preflight OK"
fresh; printf '<<<<<<< x\n' > t.tsv; commit; expect "conflict marker in a TSV" 1 "t.tsv:1:"

# --- privacy. The planted text is put together here, so that this file has no leak itself.
at=@
leak() {    # leak <name> <text>: added in one commit and removed in the next
    fresh; echo "$2" > notes.md; commit; local sha; sha=$(git rev-parse --short=9 HEAD)
    rm notes.md; commit; secret=$2
    expect "history only: $1" 1 "$sha notes.md"
}
leak "home path" "/ho""me/someone/run"
leak "user name" "by $(id -un) today"
leak "host name" "on $(hostname)"
for tld in com de uk fr ch nl io ac.uk; do leak "address, .$tld" "someone${at}uni-x.$tld"; done
leak "IP address" "host 100.64"".1.2."
leak "IP address in a URL" "http://10.1"".2.3:80/x"
fresh; secret="someone${at}uni-x.de"; git commit -q --allow-empty -m "ask $secret"
expect "address in a commit message" 1 "(commit message)"
fresh; secret="/ho""me/someone/x"; printf '\0\1%s\0' "$secret" > fig.bin; commit; expect "path in a binary file" 1 "fig.bin"
fresh; secret="++ /ho""me/someone/x"; echo "$secret" > notes.md; commit; expect "added line that starts with ++" 1 "notes.md"
fresh
git switch -qc side; echo a > side.md; commit; git switch -q work; echo b > w.md; commit
git merge -q --no-commit side; secret="/ho""me/someone/x"; echo "$secret" >> w.md; commit "merge"
expect "leak made in a merge commit" 1 "w.md"
fresh; git commit -q --allow-empty -m "x" -m "Co-Authored-By: A <noreply${at}anthropic.com>"
echo 'Base.@assert x; uses: actions/checkout@v7; 127.0.0.1:80; 1.2.3; 1.2.3.4.5' > notes.md; commit
expect "allowed: attribution line, macros, versions, loopback" 0 "preflight OK"

# --- protected paths
fresh; git mv src/engine.jl lib/PottsModels/src/engine.jl; commit
expect "engine file moved into lib/PottsModels/src" 1 "src/engine.jl"
for f in ext/A.jl lib/CorePotts/a.jl lib/LatticeFields/a.jl lib/LatticePDE/a.jl test/runner/a.jl test/shared/a.jl \
    .github/a.yml tools/a.sh Project.toml lib/PottsModels/Project.toml lib/PottsModels/test/test_groups.toml \
    lib/PottsModels/kaimon.toml docs/design/DECISIONS-INDEX.md AGENTS.md CLAUDE.md docs/agent-memory/MEMORY.md docs/agent-memory/paper-models.md .claude/agents/a.md Manifest.toml; do
    fresh; mkdir -p "$(dirname "$f")"; echo x >> "$f"; commit
    expect "protected: $f" 1 "       $f"
done

fresh; echo x > 'src/q"uote.jl'; commit; expect "path that Git quotes" 1 "a changed path has a quote"

# --- coordinator
fresh; printf '\n## D-002 Second\n' >> docs/design/DECISIONS.md; commit
expect "DECISIONS.md appended, model agent" 1 "docs/design/DECISIONS.md"
expect "DECISIONS.md appended, coordinator" 0 "preflight OK" --coordinator
fresh; sed -i '/One/d' docs/design/DECISIONS.md; commit
expect "DECISIONS.md line deleted, coordinator" 1 "append-only" --coordinator
fresh; git rm -q docs/design/DECISIONS.md; commit
expect "DECISIONS.md deleted, coordinator" 1 "append-only" --coordinator
fresh; mkdir -p docs/agent-memory; for f in docs/design/{DECISIONS-INDEX,ROADMAP}.md AGENTS.md CLAUDE.md docs/agent-memory/{MEMORY,paper-models}.md; do echo x >> "$f"; done; commit
expect "index, memory and roadmap, coordinator" 0 "preflight OK" --coordinator
fresh; echo x >> src/engine.jl; commit
expect "engine edit, coordinator" 1 "src/engine.jl" --coordinator
fresh; mkdir -p .claude/agents; echo x > .claude/agents/a.md; commit
expect "role file edit, coordinator" 1 ".claude/agents/a.md" --coordinator

# --- records
fresh; echo '2	9' >> "$rec/runs.tsv"; commit
expect "runs.tsv changed, provenance.toml not" 1 "runs.tsv does not match its hash"
fresh; git rm -q "$rec/runs.tsv"; commit
expect "hashed table deleted" 1 "runs.tsv is not in the commit"
fresh; git rm -q "$rec/runs.tsv"; sed -i '/^"runs.tsv"/d' "$rec/provenance.toml"; commit
expect "hashed table and its row deleted" 1 "runs.tsv was removed from the [sha256] table"
fresh; git rm -q "$rec/provenance.toml"; commit
expect "provenance.toml deleted" 1 "provenance.toml was deleted"
fresh; echo "$rec/runs.tsv" > .gitignore; git rm -q --cached "$rec/runs.tsv"; commit
expect "hashed table on disk but not committed" 1 "runs.tsv is not in the commit"
fresh; git rm -q "$data/90/scripts/run.jl"; commit
expect "hashed script deleted" 1 "scripts/run.jl is not in the commit"
fresh; sed -i 's/^"runs.tsv" = "../"runs.tsv" = "/' "$rec/provenance.toml"; commit
expect "malformed hash row" 1 "unreadable [sha256] row"
fresh; echo 'model() = 3' > lib/PottsModels/src/model.jl; commit
expect "source changed after the runs" 0 "CHECK record 90/record-1: src/model.jl"
fresh; echo note > "$rec/README.md"; commit
expect "touched record, hashes match" 0 "preflight OK"
fresh; echo y > "$data/80/old/README.md"; commit
expect "older record without a table" 0 "NOTE record 80/old"
fresh; echo y >> "$data/80/old/runs.tsv"; commit
expect "older record without a table, table changed" 0 "CHECK record 80/old: published files without a [sha256] row changed"
fresh; mkdir -p "$data/91/new"; echo 'commit = "a"' > "$data/91/new/provenance.toml"; commit
expect "new record without a table" 1 "no [sha256] table"

# a new record in data/91, complete: row <name> <file> adds a hash
row() { echo "\"$1\" = \"$(sum "$2")\"" >> "$new/provenance.toml"; }
new_record() {
    fresh; new="$data/91/${1:-new}"; mkdir -p "$new"
    echo 1 > "$new/runs.tsv"; echo PASS > "$new/verdicts.tsv"; echo r > "$new/README.md"
    printf 'commit = "a"\n%s\n[sha256]\n' "${2:-}" > "$new/provenance.toml"
    row runs.tsv "$new/runs.tsv"; row verdicts.tsv "$new/verdicts.tsv"; row src/model.jl lib/PottsModels/src/model.jl
}
new_record; commit; expect "new record, complete" 0 "preflight OK"
new_record "with space"; commit; expect "new record, space in its name" 0 "preflight OK"
new_record "with space"; echo 2 > "$new/runs.tsv"; commit
expect "space in its name, table changed" 1 "91/with space: runs.tsv does not match"
new_record; sed -i '/^"verdicts/d' "$new/provenance.toml"; commit
expect "new record, table without a row" 1 "       verdicts.tsv"
new_record; sed -i '/^"src/d' "$new/provenance.toml"; commit
expect "new record, no model source row" 1 "no [sha256] row for the model source"
new_record; printf '\n[scripts_sha256]\n"run.jl" = "x"\n' >> "$new/provenance.toml"; commit
expect "a sha256 table that is not read" 0 "NOTE record 91/new: not read, use [sha256]: [scripts_sha256]"
fresh; git switch -q main; echo x > "$rec/extra.tsv"; sed -i '/^"src/d' "$rec/provenance.toml"; commit
git switch -q work; git merge -q main -m merge; echo note > "$rec/README.md"; commit
expect "published record, table without a row" 0 "NOTE record 90/record-1: committed files without"
expect "published record, no model source row" 0 "NOTE record 90/record-1: no [sha256] row for the model source"
echo y > "$rec/extra.tsv"; commit
expect "published record, table without a row changed" 0 "CHECK record 90/record-1: published files without a [sha256] row changed"
new_record; row "$(cut -d/ -f3- <<< "$data/90/scripts/run.jl")" "$data/90/scripts/run.jl"; commit
expect "script named from lib/PottsModels" 0 "preflight OK"
new_record superseded/old; mkdir "$data/91/scripts"; echo s > "$data/91/scripts/run.jl"
row scripts/run.jl "$data/91/scripts/run.jl"; commit
expect "superseded record, one level deeper" 0 "preflight OK"

# --- not_committed
declared=$'not_committed = [\n  "a.cells", # large\n  "b.cells",\n]'
omit() { new_record new "$declared"; echo a > a; echo b > b; row a.cells a; row b.cells b; rm a b; }
omit; commit; expect "declared files, never committed" 0 "CHECK record 91/new: 2 hashed files declared not_committed"
omit; sed -i '/"b.cells",/d' "$new/provenance.toml"; commit
expect "one missing file is not declared" 1 "hashed file b.cells is not in the commit"
omit; sed -i 's/"a.cells", # large/"*.cells",/' "$new/provenance.toml"; commit
expect "a glob declares nothing" 1 "hashed file a.cells is not in the commit"
omit; sed -i '/^"a.cells" =/d' "$new/provenance.toml"; commit
expect "declared without a hash row" 1 "a.cells is in not_committed but has no [sha256] row"
omit; echo a > "$new/a.cells"; commit; git rm -q "$new/a.cells"; commit
expect "declared, but added and deleted in the branch" 1 "hashed file a.cells is not in the commit"
omit; commit; git switch -qc side HEAD~1; mkdir -p "$new"; echo a > "$new/a.cells"; commit; git switch -q work; git merge -q -s ours side -m merge
expect "declared, but committed on a merged side branch" 1 "hashed file a.cells is not in the commit"
fresh; git rm -q "$rec/runs.tsv"; sed -i '1i not_committed = ["runs.tsv"]' "$rec/provenance.toml"; commit
expect "table of the base deleted, then declared" 1 "hashed file runs.tsv is not in the commit"
omit; echo a > "$new/a.cells"; commit; git mv "$new" "$data/91/superseded"; rm "$data/91/superseded/a.cells"; commit
expect "record renamed, file dropped, declared" 1 "hashed file a.cells is not in the commit"
omit; echo other > "$new/a.cells"; commit; git rm -q "$new/a.cells"; commit
expect "declared, but committed with other content" 1 "hashed file a.cells is not in the commit"
omit; echo a > "$new/x.cells"; commit; git rm -q "$new/x.cells"; commit
expect "file dropped, row renamed, declared" 1 "hashed file a.cells is not in the commit"
omit; sed -i 's/^"src\/model.jl"/"src\/ghost.jl"/; s/"b.cells",$/"b.cells", "src\/ghost.jl",/' "$new/provenance.toml"; commit
expect "model source that does not exist, declared" 1 "src/ghost.jl is a model source and cannot be in not_committed"
expect "model source that does not exist, missing" 1 "hashed file src/ghost.jl is not in the commit"
new_record; mv "$new/runs.tsv" "$data/91/runs.tsv"; echo 9 >> "$data/91/runs.tsv"; commit
expect "table moved up and edited" 1 "hashed file runs.tsv is not in the commit"
new_record; mkdir "$data/91/sub"; echo 9 > "$data/91/sub/a.tsv"; row sub/a.tsv "$new/runs.tsv"; commit
expect "table in a folder moved up and edited" 1 "hashed file sub/a.tsv is not in the commit"

# --- no provenance.toml
fresh; mkdir -p "$data/92/figure"; echo 1 > "$data/92/figure/a.tsv"; commit
expect "tables without a provenance.toml" 0 "NOTE 92/figure: tables without a provenance.toml"
fresh; mkdir -p "$data/92/figure"; echo 1 > "$data/92/figure/a\"b.tsv"; commit
expect "table with a quoted name, and the script ends" 1 "hides it from the checks below: rename it"
new_record; commit; git rm -q "$new/provenance.toml"; echo 9 > "$new/runs.tsv"; commit
expect "provenance.toml of the branch deleted" 0 "CHECK 91/new: the branch deleted its provenance.toml"
new_record; commit; git rm -rq "$new"; commit
expect "record of the branch removed" 0 "NOTE 91/new: record added and removed in the branch"
omit; commit; git rev-parse main > .git/shallow
expect "declared, shallow history" 1 "hashed file a.cells is not in the commit"

# --- Runic
fresh; POTTS_PREFLIGHT_JULIA=$tmp/runic-bad expect "Runic finds a problem" 1 "Runic did not pass"
fresh; POTTS_PREFLIGHT_JULIA=$tmp/none expect "Runic cannot run" 1 "Runic did not pass"

echo "$passed passed, $failed failed"
[ "$failed" = 0 ]
