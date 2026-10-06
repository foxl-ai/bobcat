#!/bin/bash
# chainledger.sh: ledgers of the c561 chain's parts, each up to the decision the next part picked up
cd /opt/pokemon/src
export POKEMON_ROM=/opt/pokemon/game.gbc PYTHONPATH=/opt/pokemon/src
mkdir -p /opt/pokemon/ledgers/c561
O=/opt/pokemon/out
i=0
for pair in "final561-fc160c5 c561a-4dd5e6c" "c561a-4dd5e6c c561b-ca0f03b" "c561b-ca0f03b c561c-8aa8925" "c561c-8aa8925 c561d-f9af8df" "c561d-f9af8df c561e-22a9ab3" "c561e-22a9ab3 -"; do
  set -- $pair; i=$((i+1))
  lim=999999
  if [ "$2" != "-" ]; then lim=$(grep -o 'decision [0-9]*' $O/$2/CONTINUES.txt | grep -o '[0-9]*'); fi
  if [ "$lim" = "99999" ]; then  # a save made with the guide step patched, from the part's last state:
    # the decisions asked up to its frame (c561c and c561d ran 56 and 32 past their last periodic save)
    F=$(grep -o 'frame [0-9]*' $O/$2/CONTINUES.txt | grep -o '[0-9]*')
    lim=$(python3 -c "import json,sys; print(sum(1 for l in open('$O/$1/decisions.jsonl') if l.strip() and (r := json.loads(l)).get('kind') != 'journey' and (r.get('frames') or 0) <= $F))"); fi
  /opt/pokemon/venv/bin/python -m demos.pokemon.ledger --run $O/$1 --states --limit $lim --out /opt/pokemon/ledgers/c561/part$i.json > /opt/pokemon/ledgers/c561/part$i.log 2>&1 && echo "part $i $1 limit $lim ok" || echo "part $i failed"
done
