import NormalForm.Core.SizeRuns

/-!
# `proofs/sizes.json` is what Lean writes

The build fails here where the file is not the list of `Core/SizeRuns`. In `proofs/`, this writes it again. Put it in another file
first, as the build reads this one:

```bash
echo 'import NormalForm.Core.SizeRuns
#eval IO.print NormalForm.Core.Sizes.file' | lake env lean --stdin
```
-/
namespace NormalForm.Core.Sizes

run_cmd unless file = include_str "../../sizes.json" do
  throwError "proofs/sizes.json is not the list of runs: write it again, as the top of this file says"

end NormalForm.Core.Sizes
