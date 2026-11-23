-- GHC.Stack: bhc keeps no call stacks, so a stack is always empty and
-- withFrozenCallStack is the identity.
import GHC.Stack

shout :: HasCallStack => String -> String
shout s = withFrozenCallStack (s ++ "!")

main :: IO ()
main = do
  putStrLn (shout "hello")
  print (null (getCallStack emptyCallStack))
