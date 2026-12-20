module Main where
import Text.Read (readMaybe)
data T = T Int | U { f :: Bool } deriving (Show, Read, Eq)
r1 :: Read a => String -> a
r1 s = read s
r2 :: Read a => String -> Maybe a
r2 = readMaybe
r3 :: Read a => String -> Maybe [a]
r3 s = readMaybe s
r4 :: (Read a, Read b) => String -> (a, Maybe b)
r4 s = read s
r5 :: (Read a, Show a) => a -> String -> String
r5 d s = maybe (show d) show (r2 s `asTypeOf` Just d)
main :: IO ()
main = do
  print (r1 "3" :: Int)
  print (r1 "[T 3,U {f = True}]" :: [T])
  print (r2 "x" :: Maybe Int, r2 " 4 " :: Maybe Int, r2 "2.5" :: Maybe Double)
  print (r3 "[1,2]" :: Maybe [Int])
  print (r4 "('a',Just \"b\")" :: (Char, Maybe String))
  putStrLn (r5 (T 1) "T 5")
  putStrLn (r5 (T 1) "oops")
  print (map (r1 :: String -> Maybe (Maybe Int)) ["Just (Just (-3))", "Nothing"])
  print (r2 "Just Just 3" :: Maybe (Maybe (Maybe Int)))
  print (r3 "[HW,(HW)]" :: Maybe [H])
  print (read "[HW,HW]" :: [H], readMaybe "(1,HW)" :: Maybe (Int, H))
  print (r2 "B (Just 'x') [HW]" :: Maybe (B (Maybe Char)))
  print (reads "[Just 1] tail" :: [([Maybe Int], String)])
  print (rr "7 rest" :: [(Int, String)])
rr :: Read a => String -> [(a, String)]
rr = reads
data H = H deriving (Show, Eq)
instance Read H where
  readsPrec _ s = [(H, r) | ("HW", r) <- lex s] ++ [(x, r) | ("(", r0) <- lex s, (x, r1') <- reads r0, (")", r) <- lex r1']
data B a = B a [H] deriving (Show, Read)
