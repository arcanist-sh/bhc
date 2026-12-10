class Show a => C a where
  r :: a -> String
  r = show
  r2 :: a -> String
  r2 x = "<" ++ show x ++ ">"

data T = T Int deriving Show
instance C T
instance C Bool where
  r b = if b then "yes" else "no"

main :: IO ()
main = do
  putStrLn (r (T 1))
  putStrLn (r2 (T 2))
  putStrLn (r True ++ r2 False)
