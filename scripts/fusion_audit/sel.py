from nine import ask, say
for n, k in ((9, 3), (9, 4), (40, 3)):
    F = f"for a in 0..{n}:\n"; one = F + "  x = load X[a]\n  O[a] = x\n"
    T = {"question mark, a load a side": F + f"  x = load X[a]\n  y = load X[a]\n  z = a < {k} ? x : y\n  O[a] = z\n",
         "select, a load a row": F + f"  x = load X[a]\n  y = load X[a]\n  z = select:\n    x when a < {k}\n    y when true\n  O[a] = z\n",
         "clamped to nought": F + f"  x = load X[a < {k} ? a : 0]\n  y = load X[a]\n  z = select:\n    x when a < {k}\n    y when true\n  O[a] = z\n",
         "clamped, the load one": F + f"  x = load X[a < {k} ? a : a]\n  O[a] = x\n",
         "each row its own range": F + f"  x = load X[min(a, {k-1})]\n  y = load X[max(a, {k})]\n  z = select:\n    x when a < {k}\n    y when true\n  O[a] = z\n"}
    K = ask([one, *T.values()])
    for i, t in enumerate(T, 1): print(n, k, f"{t:32} free {say(K[0]['key'], K[i]['key'])}   every {say(K[0]['every'], K[i]['every'])}")
