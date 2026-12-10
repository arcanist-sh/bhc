-- A Show-style class: the list instance's method is the ELEMENT's
-- list method, from the instance context's dictionary.
class Pretty a where
  pretty :: a -> String
  prettyList :: [a] -> String
  prettyList xs = "[" ++ concatMap pretty xs ++ "]"

instance Pretty Bool where
  pretty True = "T"
  pretty False = "F"

instance Pretty Char where
  pretty c = [c]
  prettyList s = "'" ++ s ++ "'"

instance Pretty a => Pretty [a] where
  pretty = prettyList

instance (Pretty a, Pretty b) => Pretty (a, b) where
  pretty (a, b) = "<" ++ pretty a ++ "," ++ pretty b ++ ">"

instance Pretty a => Pretty (Maybe a) where
  pretty Nothing = "-"
  pretty (Just x) = pretty x

main :: IO ()
main = do
  putStrLn (pretty [True, False])
  putStrLn (pretty "hi")
  putStrLn (pretty [[True], [False, True]])
  putStrLn (pretty ["ab", "c"])
  putStrLn (pretty [(True, Just False), (False, Nothing)])
