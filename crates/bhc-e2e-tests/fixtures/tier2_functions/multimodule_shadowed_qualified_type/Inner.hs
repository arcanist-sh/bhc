module Inner (Doc(..), mk, unDoc) where

data Doc a = Doc a String

mk :: String -> Doc ()
mk s = Doc () s

unDoc :: Doc a -> String
unDoc (Doc _ s) = s
