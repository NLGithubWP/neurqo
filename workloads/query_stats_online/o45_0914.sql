SELECT COUNT(*) FROM comments as c, postHistory as ph, users as u WHERE c.UserId = u.Id AND ph.UserId = u.Id AND u.CreationDate<='2013-06-03 13:15:02'::timestamp AND u.DownVotes>=0 AND u.Views<=1;
