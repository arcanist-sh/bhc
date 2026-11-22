-- Record construction with fields written out of declaration order, and
-- with a field left out that is never read (GHC: a warning, and an error
-- only when forced).
module Main where

data Mode = PageMode | OneLine deriving (Show, Eq)

data Style = Style { mode :: Mode, lineLength :: Int, ribbons :: Double }

style :: Style
style = Style { lineLength = 100, ribbons = 1.5, mode = PageMode }

data S = S { a :: Int, b :: String, c :: Bool } deriving Show

f :: S -> String
f S { c = True, a = n } = "c " ++ show n
f S { b = s } = s

main :: IO ()
main = do
  print (lineLength style)
  print (ribbons style)
  print (mode style)
  let s = S { c = True, a = 7, b = "hi" }
  print s
  putStrLn (f s)
  putStrLn (f s { c = False, b = "upd" })
  let partial = S { b = "partial", a = 1 }
  putStrLn (b partial)
  print (a partial)
