import NormalForm.Core.OpsJson

/-!
# `proofs/ops.json` is what Lean writes

The build fails here where the file is not the table. In `proofs/`, this writes it again:

```bash
echo 'import NormalForm.Core.OpsJson
#eval IO.print NormalForm.Core.Ops.File.file' | lake env lean --stdin > ops.json
```
-/
namespace NormalForm.Core.Ops.File

-- Every operation in it has a name.
#guard !file.contains '?'

run_cmd unless file = include_str "../../ops.json" do
  throwError "proofs/ops.json is not the table: write it again, as the top of this file says"

end NormalForm.Core.Ops.File
