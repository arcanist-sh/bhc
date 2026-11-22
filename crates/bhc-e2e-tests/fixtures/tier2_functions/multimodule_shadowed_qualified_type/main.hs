-- A local type wrapping an imported type of the same name, written
-- qualified (pretty: `newtype Doc = Doc (Ann.Doc ())`).
module Main where

import qualified Inner as Ann

newtype Doc = Doc (Ann.Doc ())

render :: Doc -> String
render (Doc d) = Ann.unDoc d

main :: IO ()
main = putStrLn (render (Doc (Ann.mk "hello")))
