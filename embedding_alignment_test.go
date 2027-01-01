package llm_test

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/provider/google"
	"github.com/tdrn-org/go-llm/provider/ollama"
	"github.com/tdrn-org/go-llm/provider/openai"
)

func TestEmbeddingAlignment(t *testing.T) {
	for _, tc := range []struct {
		name, normal, short, uneven, canonical string
		provider                               func(*testing.T, *url.URL) (llm.Provider, error)
	}{
		{"OpenAI", `{"model":"resolved","data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,2]}]}`, `{"data":[{"index":0,"embedding":[1,2]}]}`, `{"data":[{"index":0,"embedding":[1,2]},{"index":1,"embedding":[3]}]}`, "resolved", func(_ *testing.T, u *url.URL) (llm.Provider, error) { return openai.NewProvider(u, "test-key") }},
		{"Ollama", `{"model":"resolved","embeddings":[[1,2],[3,4]]}`, `{"embeddings":[[1,2]]}`, `{"embeddings":[[1,2],[3]]}`, "resolved", func(_ *testing.T, u *url.URL) (llm.Provider, error) { return ollama.NewServerProvider(u, "") }},
		{"Google", `{"embeddings":[{"values":[1,2]},{"values":[3,4]}]}`, `{"embeddings":[{"values":[1,2]}]}`, `{"embeddings":[{"values":[1,2]},{"values":[3]}]}`, "requested", func(t *testing.T, u *url.URL) (llm.Provider, error) {
			t.Setenv("GOOGLE_GEMINI_BASE_URL", u.String())
			return google.NewProvider(t.Context(), "test-key")
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, sample := range []struct {
				name, body string
				texts      []string
				valid      bool
			}{
				{"ready", tc.normal, []string{"one", "two"}, true},
				{"short", tc.short, []string{"one", "two"}, false},
				{"uneven", tc.uneven, []string{"one", "two"}, false},
				{"empty", "", nil, true},
			} {
				t.Run(sample.name, func(t *testing.T) {
					s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
						if sample.name == "empty" {
							t.Error("empty batch called the provider")
						}
						w.Header().Set("Content-Type", "application/json")
						fmt.Fprint(w, sample.body)
					}))
					t.Cleanup(s.Close)
					u, err := url.Parse(s.URL)
					require.NoError(t, err)
					p, err := tc.provider(t, u)
					require.NoError(t, err)
					e := p.NewTextEmbedder("requested", 8)
					if tc.name == "Google" { // Gemini expects a path-qualified model.
						e = p.NewTextEmbedder("models/requested", 8)
					}
					r, err := e.Embed(t.Context(), sample.texts, llm.EmbedPurposeRetrievalDocument)
					if !sample.valid {
						require.Error(t, err)
						if sample.name == "short" {
							require.ErrorIs(t, err, llm.ErrEmbeddingCountMismatch)
						}
						require.Nil(t, r)
						return
					}
					require.NoError(t, err)
					require.NotNil(t, r)
					if sample.name == "empty" {
						require.Empty(t, r.Embeddings)
						require.Zero(t, r.Dimension)
						require.Equal(t, e.ModelID(), r.ModelID)
						return
					}
					require.Equal(t, [][]float32{{1, 2}, {3, 4}}, r.Embeddings)
					if tc.name == "Google" {
						require.Equal(t, "models/requested", r.ModelID.ID)
					} else {
						require.Equal(t, tc.canonical, r.ModelID.ID)
					}
					require.Equal(t, 2, r.Dimension)
				})
			}
		})
	}
}

func TestOpenAIEmbeddingIndexRejection(t *testing.T) {
	for name, body := range map[string]string{
		"duplicate":    `{"data":[{"index":0,"embedding":[1]},{"index":0,"embedding":[2]}]}`,
		"negative":     `{"data":[{"index":0,"embedding":[1]},{"index":-1,"embedding":[2]}]}`,
		"out-of-range": `{"data":[{"index":0,"embedding":[1]},{"index":2,"embedding":[2]}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, body)
			}))
			t.Cleanup(s.Close)
			u, err := url.Parse(s.URL)
			require.NoError(t, err)
			p, err := openai.NewProvider(u, "test-key")
			require.NoError(t, err)
			got, err := p.NewTextEmbedder("requested", 1).Embed(t.Context(), []string{"one", "two"}, llm.EmbedPurposeRetrievalDocument)
			require.ErrorContains(t, err, "embedding index")
			require.Nil(t, got)
		})
	}
}
