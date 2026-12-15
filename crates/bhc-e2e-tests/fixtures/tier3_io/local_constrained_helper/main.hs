-- A local helper with its own class constraint takes its own dictionary,
-- not the enclosing function's: `sh True` shows a Bool, `eqAll` compares
-- Chars, and a recursive local passes its dictionary on.
f :: Show a => a -> (String, String)
f n = (sh n, sh True)
  where
    sh :: Show b => b -> String
    sh b = show b ++ "!"

g :: Eq a => a -> a -> (Bool, Bool)
g x y = (x == y, eqAll "aa")
  where
    eqAll :: Eq c => [c] -> Bool
    eqAll (c : d : rest) = c == d && eqAll (d : rest)
    eqAll _ = True

h :: Show a => a -> [String]
h x = render 3 x
  where
    render :: Show b => Int -> b -> [String]
    render 0 _ = []
    render k v = show v : render (k - 1) v

main :: IO ()
main = do
  print (f (3 :: Int))
  print (f "s")
  print (g (1 :: Int) 2)
  print (h (Just 'x'))
