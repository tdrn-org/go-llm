// Package embedding contains shared checks for provider embedding responses.
package embedding

import "fmt"

// Dimension checks that every input has a nonempty vector of the same size.
func Dimension(embeddings [][]float32) (int, error) {
	if len(embeddings) == 0 {
		return 0, nil
	}
	dimension := len(embeddings[0])
	if dimension == 0 {
		return 0, fmt.Errorf("embedding at index 0 is empty")
	}
	for i, vector := range embeddings[1:] {
		if len(vector) != dimension {
			return 0, fmt.Errorf("embedding at index %d has dimension %d, expected %d", i+1, len(vector), dimension)
		}
	}
	return dimension, nil
}
