//
// Copyright (c) 2026-2027 Holger de Carne
// SPDX-License-Identifier: MIT
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm

import (
	"context"
)

// EmbedPurpose type defines the possible embedding purposes.
type EmbedPurpose string

const (
	// EmbedPurposeRetrievalDocument is used to create document based
	// embeddings suitable for later retrievals.
	EmbedPurposeRetrievalDocument EmbedPurpose = "retrieval_document"
	// EmbedPurposeRetrievalQuery is used to create embeddings suitable
	// for retrieving.
	EmbedPurposeRetrievalQuery EmbedPurpose = "retrieval_query"
)

type EmbedOption interface {
	Apply(embedder Embedder, req any) error
}

// EmbedResponse defines the result of an embed call.
type EmbedResponse struct {
	// Embeddings contains the LLM generated embeddings.
	Embeddings [][]float32
	// Dimension is the actual vector length, or zero for an empty batch.
	Dimension int
	// ModelID identifies the returned model, or the requested model when
	// the provider does not supply an ID.
	ModelID ModelID
}

// EmptyEmbedResponse creates an empty [EmbedResponse] for the given model id.
func EmptyEmbedResponse(modelID ModelID) *EmbedResponse {
	return &EmbedResponse{Embeddings: [][]float32{}, ModelID: modelID}
}

// TextEmbedder defines the common interface for all embedding generators.
type Embedder interface {
	// Provider gets the [Provider] of this instance.
	Provider() Provider
	// ModelID gets the model id used for this instance.
	ModelID() ModelID
}

// TextEmbedder defines the interface for a text embedding generator.
type TextEmbedder interface {
	Embedder
	// Embed generates the embeddings for the given input.
	Embed(ctx context.Context, texts []string, purpose EmbedPurpose, options ...EmbedOption) (*EmbedResponse, error)
}
