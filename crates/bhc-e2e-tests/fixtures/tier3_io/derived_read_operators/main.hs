module Main where
infixr 5 :|
infixl 6 :+:
data P a = a :| [a] deriving (Show, Read, Eq)
data Q = Int :+: Int | Q `Pl` Int | N Int deriving (Show, Read, Eq)
data O a = O a deriving (Show)
main :: IO ()
main = do
  print (read "1 :| [2,3]" :: P Int)
  print (read " ( 1 :| [2,3] ) " :: P Int)
  print (read "1 :+: 2" :: Q)
  print (read "[N 3,1 :+: 2]" :: [Q])
  print (read "Just (1 :+: 2)" :: Maybe Q)
  putStrLn (showsPrec 11 (1 :| [2 :: Int]) "")
  putStrLn (showsPrec 5 (1 :| [2 :: Int]) "")
  putStrLn (showsPrec 6 (1 :+: 2) "")
  putStrLn (showsPrec 7 (1 :+: 2) "")
  putStrLn (showsPrec 11 (O 'a') "")
  putStrLn (showsPrec 11 (Just 'a') "")
  print (N 1 `Pl` 2)
