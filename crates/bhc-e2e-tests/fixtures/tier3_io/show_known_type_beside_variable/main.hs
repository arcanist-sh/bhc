module Main where
class D a where
  val :: a -> Int
instance D Int where
  val = id
com2 :: (D a, Show b) => a -> b -> String
com2 a b = show (val a) ++ show b
com3 :: Show b => Int -> b -> String
com3 a b = show a ++ show b
main :: IO ()
main = do
  putStrLn (com3 (3 :: Int) (Just "x"))
  putStrLn (com2 (3 :: Int) (Just "x"))
