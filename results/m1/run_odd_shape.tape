Output results/m1/run_odd_shape.gif
Set Shell "zsh"
Set FontSize 15
Set Width 1320
Set Height 700
Set Theme "Catppuccin Mocha"
Set Padding 16
Set TypingSpeed 25ms

Type ".venv/bin/python -m lang run kernels/m1/vec_add.x --ref kernels/m1/vec_add_ref.py --shape 1 --shape 7 --shape 15 --shape 31 --shape 33 --skip-bench"
Enter
Sleep 4s

Type ".venv/bin/python -m lang run kernels/m1/row_sum.x --ref kernels/m1/row_sum_ref.py --shape 7,31 --shape 5,33 --skip-bench"
Enter
Sleep 4s
