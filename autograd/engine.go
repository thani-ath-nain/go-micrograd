package autograd

import (
	"fmt"
	"math"
)

type NodeSet map[*Value]struct{}

type Value struct {
	data     float64
	grad     float64
	backward func()
	prev     NodeSet
	op       string
}

func NewValue(data float64, opts ...ValueOption) *Value {
	v := &Value{
		data:     data,
		grad:     0.0,
		backward: func() {},
		prev:     make(NodeSet),
		op:       "",
	}
	for _, opt := range opts {
		opt(v)
	}
	return v
}

func (v *Value) Add(other *Value) *Value {
	newData := v.data + other.data
	out := NewValue(newData, WithChildren(v, other), WithOp("+"))
	backward := func() {
		v.grad += 1.0 * out.grad
		other.grad += 1.0 * out.grad
	}
	out.backward = backward
	return out
}

func (v *Value) Mul(other *Value) *Value {
	newData := v.data * other.data
	out := NewValue(newData, WithChildren(v, other), WithOp("*"))
	backward := func() {
		v.grad += other.data * out.grad
		other.grad += v.data * out.grad
	}
	out.backward = backward
	return out
}

func (v *Value) Pow(y float64) *Value {
	newData := math.Pow(v.data, y)
	out := NewValue(newData, WithChildren(v), WithOp(fmt.Sprintf("**%.2f", y)))
	backward := func() {
		xnmo := math.Pow(v.data, y-1) // x^n-1
		v.grad += (y * xnmo) * out.grad
	}
	out.backward = backward
	return out
}

func (v *Value) Relu() *Value {
	out := NewValue(max(v.data, 0), WithChildren(v), WithOp("ReLU"))
	backward := func() {
		if out.data > 0.0 {
			v.grad += out.grad
		}
	}
	out.backward = backward
	return out
}

func (v *Value) Backward() {
	topo := []*Value{}
	visited := make(map[*Value]bool)
	var buildTopo func(*Value)
	buildTopo = func(v *Value) {
		if !visited[v] {
			visited[v] = true
			for child := range v.prev {
				buildTopo(child)
			}
			topo = append(topo, v)
		}
	}
	buildTopo(v)
	v.grad = 1.0
	for i := len(topo) - 1; i >= 0; i-- {
		node := topo[i]
		node.backward()
	}
}

func (v *Value) Neg() {
	v.data = v.data * -1
}

func (v *Value) Sub(other *Value) {
	other.Neg()
	v.Add(other)
}

func (v *Value) String() string {
	return fmt.Sprintf("Value(data=%.4f, grad=%.4f, op='%s')", v.data, v.grad, v.op)
}
