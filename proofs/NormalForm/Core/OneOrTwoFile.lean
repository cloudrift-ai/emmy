import NormalForm.Core.OneOrTwo

/-!
# `proofs/one_or_two.loop` is what Lean writes

The build fails here where the file is not the pairs of `Core/OneOrTwo`. In `proofs/`, this writes it again. Put it in another file
first, as the build reads this one:

```bash
echo 'import NormalForm.Core.OneOrTwo
#eval IO.print NormalForm.Core.OneOrTwo.file' | lake env lean --stdin
```
-/
namespace NormalForm.Core.OneOrTwo

run_cmd unless file = include_str "../../one_or_two.loop" do
  throwError "proofs/one_or_two.loop is not what Lean writes: write it again, as the top of this file says"

end NormalForm.Core.OneOrTwo
