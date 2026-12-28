import NormalForm.Core.ChoicesJson

/-!
# `proofs/ops.json` and `proofs/choices.json` are what Lean writes

The build fails here where a file is not. In `proofs/`, this writes them again:

```bash
echo 'import NormalForm.Core.OpsJson
#eval IO.print NormalForm.Core.Ops.File.file' | lake env lean --stdin > ops.json
echo 'import NormalForm.Core.ChoicesJson
#eval IO.print NormalForm.Core.Ops.File.choices' | lake env lean --stdin > choices.json
```
-/
namespace NormalForm.Core.Ops.File

-- Every operation in it has a name. In the other file the only `?` are those of the choices.
#guard !file.contains '?' ∧ !choices.contains "\"?" ∧ !choices.contains "(?"

run_cmd unless file = include_str "../../ops.json" do
  throwError "proofs/ops.json is not the table: write it again, as the top of this file says"

run_cmd unless choices = include_str "../../choices.json" do
  throwError "proofs/choices.json is not what Lean writes: write it again, as the top of this file says"

end NormalForm.Core.Ops.File
