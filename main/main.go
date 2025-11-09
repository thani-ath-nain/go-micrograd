package main

import (
	"micrograd/autograd"
)

func main() {
	x := autograd.NewValue(-4.0)
	z := x.Mul(autograd.NewValue(2)).Add(x.Add(autograd.NewValue(2)))
	q := z.Relu().Add(z.Mul(x))
	h := z.Mul(z).Relu()
	y := h.Add(q).Add(q.Mul(x))
	y.Backward()
	// Value(data=-4.0000, grad=46.0000, op='') Value(data=-20.0000, grad=1.0000, op='+')
}
