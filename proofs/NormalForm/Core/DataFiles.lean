import NormalForm.Core.ChoicesJson
import NormalForm.Core.KernelsJson
import NormalForm.Core.OneOrTwo
import NormalForm.Core.OpsJson
import NormalForm.Core.RewritingsJson
import NormalForm.Core.StretchesJson
import NormalForm.Core.ValuesJson

/-!
# The data files of `proofs/` are what Lean writes

The build fails here where one is not. A new file is a row here and an `input_file` in `lakefile.toml`. To write a file again, take its row:
import the file of `Core/` that has the text, print the text, and put it in another place first. In `proofs/`, for `stretches.json`:

```bash
echo 'import NormalForm.Core.StretchesJson
#eval IO.print NormalForm.Core.Stretches.file' | lake env lean --stdin > new && mv new stretches.json
```
-/
namespace NormalForm.Core

run_cmd for (name, written, found) in [
    ("ops.json", Ops.File.file, include_str "../../ops.json"),
    ("choices.json", Ops.File.choices, include_str "../../choices.json"),
    ("stretches.json", Stretches.file, include_str "../../stretches.json"),
    ("sizes.json", Sizes.file, include_str "../../sizes.json"),
    ("one_or_two.loop", OneOrTwo.file, include_str "../../one_or_two.loop"),
    ("rewritings.json", Rounding.Rewritings.file, include_str "../../rewritings.json"),
    ("kernels.json", KernelPairs.file, include_str "../../kernels.json"),
    ("values.json", ValuePairs.file, include_str "../../values.json")] do
  unless written = found do
    Lean.logError m!"proofs/{name} is not what Lean writes: write it again, as the top of this file says"

end NormalForm.Core
