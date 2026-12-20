module Main where
class P f where
  pr :: f a -> (Bool, Bool)
  ls :: f a -> [Int]
  mm :: f a -> Maybe Char
  sp :: f a -> Bool
data X a = X
instance P X where
  pr _ = (True, False)
  ls _ = [1, 2]
  mm _ = Just 'x'
  sp _ = True
u3 :: (P f) => f a -> a -> String
u3 f a = show (pr f)
main :: IO ()
main = do
  putStrLn (u3 X 'c')
  putStrLn (show (pr X))
  print (pr X, ls X, mm X, sp X)
  putStrLn (show (ls X) ++ show (mm X) ++ show (sp X))
  mapM_ putStrLn (w X)
w :: P f => f a -> [String]
w f = [show (ls f), show (mm f), show (sp f), show (Just (pr f))]
