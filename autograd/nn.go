package autograd

import (
	"fmt"
	"math/rand/v2"
)

type Module interface {
	Parameters() []*Value
	ZeroGrad()
}

func ZeroGrad(params []*Value) {
	for _, p := range params {
		p.grad = 0.0
	}
}

type NeuronConfig struct {
	NonLin bool
}

type Neuron struct {
	w      []*Value
	b      *Value
	nonlin bool
}

func NewNeuron(nin int, config NeuronConfig) *Neuron {
	weights := make([]*Value, nin)
	for i := range nin {
		weights[i] = NewValue(rand.Float64()*2 - 1)
	}
	bias := NewValue(0.0)
	return &Neuron{
		w:      weights,
		b:      bias,
		nonlin: config.NonLin,
	}
}

func (n *Neuron) Parameters() []*Value {
	return append(n.w, n.b)
}

func (n *Neuron) ZeroGrad() {
	ZeroGrad(n.Parameters())
}

func (n *Neuron) Call(x []*Value) *Value {
	if len(n.w) != len(x) {
		panic("Input size must match the number of weights")
	}
	var dotProduct *Value
	if len(n.w) > 0 {
		dotProduct = n.w[0].Mul(x[0])
		for i := 1; i < len(n.w); i++ {
			dotProduct = dotProduct.Add(n.w[i].Mul(x[i]))
		}
	} else {
		dotProduct = NewValue(0.0)
	}
	act := dotProduct.Add(n.b)
	if n.nonlin {
		return act.Relu()
	}
	return act
}

func (n *Neuron) String() string {
	activation := "Linear"
	if n.nonlin {
		activation = "ReLU"
	}
	return fmt.Sprintf("%sNeuron(%d)", activation, len(n.w))
}

type Layer struct {
	neurons []*Neuron
}

func NewLayer(nin int, nout int, config NeuronConfig) *Layer {
	neurons := make([]*Neuron, nout)
	for i := range nout {
		neurons[i] = NewNeuron(nin, config)
	}
	return &Layer{
		neurons: neurons,
	}
}

func (l *Layer) Parameters() []*Value {
	var params []*Value
	for _, n := range l.neurons {
		params = append(params, n.Parameters()...)
	}
	return params
}

func (l *Layer) ZeroGrad() {
	ZeroGrad(l.Parameters())
}

func (l *Layer) Call(x []*Value) []*Value {
	out := make([]*Value, len(l.neurons))
	for i, n := range l.neurons {
		out[i] = n.Call(x)
	}
	return out
}

func (l *Layer) String() string {
	s := "Layer of ["
	for i, n := range l.neurons {
		s += n.String()
		if i < len(l.neurons)-1 {
			s += ", "
		}
	}
	s += "]"
	return s
}

type MLP struct {
	layers []*Layer
}

func NewMLP(nin int, nouts []int) *MLP {
	sz := append([]int{nin}, nouts...)
	layers := make([]*Layer, len(nouts))
	for i := range nouts {
		isOutputLayer := i == len(nouts)-1
		config := NeuronConfig{NonLin: !isOutputLayer}
		layers[i] = NewLayer(sz[i], sz[i+1], config)
	}
	return &MLP{
		layers: layers,
	}
}

func (m *MLP) Parameters() []*Value {
	var params []*Value
	for _, layer := range m.layers {
		params = append(params, layer.Parameters()...)
	}
	return params
}

func (m *MLP) ZeroGrad() {
	ZeroGrad(m.Parameters())
}

func (m *MLP) Call(x []*Value) *Value {
	currentX := x
	for _, layer := range m.layers {
		out := layer.Call(currentX)
		currentX = out
	}
	if len(currentX) != 1 {
		panic("MLP structure error: The final layer must have exactly one output neuron.")
	}
	return currentX[0]
}

func (m *MLP) String() string {
	s := "MLP of ["
	for i, l := range m.layers {
		s += l.String()
		if i < len(m.layers)-1 {
			s += ", "
		}
	}
	s += "]"
	return s
}
